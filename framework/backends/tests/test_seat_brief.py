#!/usr/bin/env python3
"""Every backend that can run an official fixture gives each seat the same competition brief (the unified instruction
of 10-30): the Runner composes it once (model_seats.seat_brief -> Plan.brief, kept with its digests in the Run's
task/brief/), and the compose, harbor and apptainer backends deliver exactly that text: the seat's instruction (hash
equal to the Runner's) and `game rules` = Part A + Part B over the seat's /opt/rules/RULES.md. No docker, no Slurm, no
model: the backends' delivery steps run against stand-ins.

    python3.11+ framework/backends/tests/test_seat_brief.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import apptainer_harness as ah, apptainer_plan as ap, apptainer_site as site_mod  # noqa: E402
from framework.backends import compose, harbor, model_seats as ms  # noqa: E402
from framework.backends.base import EventLog, Plan  # noqa: E402
from framework.backends.fake import FakeBackend  # noqa: E402
from framework.competition import brief as cbrief  # noqa: E402
from framework.run import canon, entries, evidence, fixture as fx, judging, runner, tasks  # noqa: E402
from framework.run.tests import shapes  # noqa: E402

TT = shapes.duel()
ARENA = {"competition_id": "c-arena", "title": "the Open Arena", "official": False, "continuity": {"mode": "fresh"},
         "schedule": {"strategy": "round_robin@1"}, "aggregate": {"rule": "pairwise_matrix+bradley_terry@1"}}
SERIES = {"competition_id": "c-series", "title": "the Series", "official": False,
          "continuity": {"mode": "persistent", "persistent": {"carry": ["workspace", "home"],
                                                              "disk": {"cap": "20GiB", "mode": "soft", "warn_at": 0.8}}},
          "schedule": {"strategy": "round_robin_serial@1"}, "aggregate": {"rule": "pairwise_matrix+bradley_terry@1"}}


def sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def view():
    d = tasks.locate(TT)
    if (d / "manifest.lock.json").is_file() and not (d / "task.toml").is_file():
        tasks.ensure_package(d)
    return tasks.view(TT)


class Composition(unittest.TestCase):
    def test_seat_brief_is_the_competitions_brief(self):
        tv = view()
        ts = ms._taskspec(tv.path)
        for comp in (ARENA, SERIES):
            b = ms.seat_brief(tv.path, tv.seats, comp)
            part_a = ms.rules_file(tv.path).read_text()
            for s in tv.seats:
                want, rules = cbrief.seat_files(comp, ts, ms.instruction(tv.path, {}), part_a)
                self.assertEqual(b["instruction"][s], want)
                self.assertEqual(b["digests"]["instruction"][s], sha(want))
                self.assertEqual(b["rules"].rstrip("\n"), rules.rstrip("\n"))
            self.assertEqual(b["digests"]["rules"], sha(b["rules"]))
            self.assertIn("# Part B: the competition rules", b["rules"])
            self.assertNotEqual(b["instruction"][tv.seats[0]], ms.instruction(tv.path, {}))
        self.assertIsNone(ms.seat_brief(tv.path, tv.seats, None))          # ad hoc: the frozen files


class RunnerComposesOnce(unittest.TestCase):
    """The Runner composes the brief once, hands it to the backend in the Plan and keeps it with the Run."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-brief-test-"))
        os.environ["RCB_POOL_LEDGER"] = str(self.tmp / "ledger.json")
        os.environ["EO_MAX_LOAD"] = "1000000"
        os.environ["EO_OFFICIAL_HOSTS"] = ""
        self.p = mock.patch.object(judging.LegacyJudge, "run_grader", lambda self_, d, t: {
            "how": "test", "reward": {"valid_trial": 1},
            "verdict": {"status": "decided", "failure": {"class": "none", "reason": None, "evidence": []}}})
        self.p.start()

    def tearDown(self):
        self.p.stop()

    def run_fixture(self, options):
        seen = {}

        class Capture(FakeBackend):
            def provision(self, plan):
                seen["plan"] = plan
                return super().provision(plan)
        tv = tasks.view(TT)
        f = fx.make(tv, {s: entries.resolve("oracle") for s in tv.seats})
        rec = runner.Runner(Capture(), runs_dir=self.tmp / "runs", refused_wait_s=0, log=lambda *a: None,
                            options=options).run(f)[-1]
        return seen["plan"], self.tmp / "runs" / f["fixture_id"] / "run-1", rec

    def test_brief_in_the_plan_and_the_run(self):
        plan, d, rec = self.run_fixture({"competition": ARENA})
        self.assertTrue(rec["outcome"]["valid"])
        kept = canon.read_json(d / "task" / "brief" / "brief.json")
        self.assertEqual(kept["digests"], plan.brief["digests"])
        for s, t in plan.brief["instruction"].items():
            self.assertEqual(sha((d / "task" / "brief" / f"instruction.{s}.md").read_text()), kept["digests"]["instruction"][s])
            self.assertEqual(sha(t), kept["digests"]["instruction"][s])
        self.assertEqual(sha((d / "task" / "brief" / "RULES.md").read_text()), kept["digests"]["rules"])
        names = {i["name"] for i in canon.read_json(d / "evidence.json")["items"]}
        self.assertIn("task:brief/brief.json", names)                   # sealed with the Run's evidence
        self.assertEqual(evidence.verify(d), [])

    def test_ad_hoc_has_no_brief(self):
        plan, d, _ = self.run_fixture({})
        self.assertIsNone(plan.brief)
        self.assertFalse((d / "task" / "brief").exists())


def runner_brief(tv, comp=ARENA):
    """The brief as the Runner composes it for this Task's seats."""
    return ms.seat_brief(tv.path, list(tv.seats), comp)


class ComposeDelivers(unittest.TestCase):
    def test_instruction_and_rules(self):
        tv = view()
        b = runner_brief(tv)
        stub = entries.resolve("stub-wake")
        with tempfile.TemporaryDirectory() as tmp:
            plan = SimpleNamespace(task=tv, options={}, brief=b, entries={s: stub for s in tv.seats},
                                   run_dir=Path(tmp) / "run", carry_out=False)
            calls, specs = [], {}
            proj = SimpleNamespace(project="p", cid=lambda svc: "c-" + svc,
                                   cp_in=lambda f, svc, dst: calls.append((Path(f).read_text(), svc, dst)),
                                   exec=lambda *a, **k: None)
            h = SimpleNamespace(plan=plan, p=proj, seat_svc=dict(tv.services), adapters=dict(plan.entries),
                                drivers={}, events=EventLog(Path(tmp) / "events.jsonl"))
            compose.ComposeBackend._competition_rules(None, h)
            self.assertEqual(sorted(c[1] for c in calls), sorted(tv.services[s] for s in tv.seats))
            for text, _, dst in calls:
                self.assertEqual(dst, ms.SEAT_RULES_PATH)
                self.assertEqual(sha(text), b["digests"]["rules"])

            def spawn(py, spec, d):
                specs[spec["seat"]] = spec
                return SimpleNamespace()
            be = SimpleNamespace(log=lambda *a: None)
            with mock.patch.object(ms, "adapter_python", lambda: "py"), mock.patch.object(ms, "spawn", spawn), \
                    mock.patch.object(ms, "await_setup", lambda *a, **k: {}):
                compose.ComposeBackend._install(be, h)
            for s in tv.seats:
                got = Path(specs[s]["instruction_file"]).read_text()     # what the seat driver hands the harness
                self.assertEqual(sha(got), b["digests"]["instruction"][s])


class ApptainerDelivers(unittest.TestCase):
    def test_instruction_and_rules(self):
        tv = view()
        b = runner_brief(tv, SERIES)
        stub = entries.resolve("stub-wake")
        ents = {s: stub for s in tv.seats}
        plan = SimpleNamespace(world_env={"DUEL_SEED": "1", "RCB_SEED": "1", "RO_SEAT_CODES": "A=x,B=y",
                                          "FIRST_PLAYER": "A"},
                               seat_env={s: entries.seat_env(ents[s], s) for s in tv.seats}, entries=ents,
                               reservation={}, run_dir=Path("/tmp/x/run-1"), run_id="X/run-1", options={},
                               brief=b, carry_out=True)
        adapters = {s: ah.driver_spec(tv, ents[s], s, plan) for s in tv.seats}
        sifs = {"world": "/i/w.sif", "seat": "/i/s.sif", "driver": "/i/d.sif",
                **{f"seat:{x}": "/i/s.sif" for x in tv.seats}}
        bundle = ap.build(tv, plan, sifs=sifs, entry_kinds={s: "model" for s in tv.seats}, egress={},
                          site=site_mod.Site(name="t", scheduler="slurm", workdir="/shared"), adapters=adapters)
        for s in tv.seats:
            self.assertEqual(sha(bundle.files[f"seats/{s}/driver/instruction.md"]), b["digests"]["instruction"][s])
            self.assertEqual(sha(bundle.files[f"seats/{s}/rules/RULES.md"]), b["digests"]["rules"])
            self.assertIn(f"seats/{s}/rules/RULES.md:{ms.SEAT_RULES_PATH}", bundle.files[f"steps/seat_{s}.sh"])
            self.assertEqual(adapters[s][0]["instruction_file"], "/eo/status/instruction.md")


class HarborDelivers(unittest.TestCase):
    def plan(self, tv, tmp, brief, options=None):
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        return Plan(run_id="X/run-1", run_dir=Path(tmp) / "run-1", task=tv, fixture={}, entries=ents,
                    world_env={"DUEL_SEED": "1"}, seat_env={s: {} for s in tv.seats}, options=dict(options or {}),
                    brief=brief)

    def test_package_and_overlay(self):
        tv = view()
        b = runner_brief(tv, SERIES)
        before = (tv.path / "instruction.md").read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            be = harbor.HarborBackend(harbor="harbor", log=lambda *a: None)
            h = be.provision(self.plan(tv, tmp, b))
            cmd = h.cmd
            pkg = Path(cmd[cmd.index("-p") + 1])
            self.assertEqual(pkg, Path(tmp) / "run-1" / "platform" / "package")
            seats = ms.task_seats(pkg)
            for s in tv.seats:            # what Harbor's multi-seat trial reads: the seat's file, else instruction.md
                rel = (seats.get(s) or {}).get("instruction")
                given = (pkg / rel).read_text() if rel else ms.strip_canary((pkg / "instruction.md").read_text())
                self.assertEqual(sha(given), b["digests"]["instruction"][s])
            overlay = json.loads(Path(cmd[cmd.index("--extra-docker-compose") + 1]).read_text())
            for s in tv.seats:
                vols = overlay["services"][tv.services[s]]["volumes"]
                self.assertEqual([v["target"] for v in vols], [ms.SEAT_RULES_PATH])
                self.assertTrue(vols[0]["read_only"])
                self.assertEqual(sha(Path(vols[0]["source"]).read_text()), b["digests"]["rules"])
            # the rest of the package is the Task's own (the seat image is built from the same files: the locked one)
            for rel in ("environment/docker-compose.yaml", "environment/seat/RULES.md", "task.toml"):
                self.assertEqual((pkg / rel).read_bytes(), (tv.path / rel).read_bytes())
            self.assertEqual((tv.path / "instruction.md").read_bytes(), before)      # never written through
            ev = [json.loads(x) for x in (Path(tmp) / "run-1" / "platform" / "events.jsonl").read_text().splitlines()]
            self.assertIn(b["digests"]["rules"], [e.get("digest") for e in ev if e.get("ev") == "competition_rules"])

    def test_ad_hoc_runs_the_package_as_it_is(self):
        tv = view()
        with tempfile.TemporaryDirectory() as tmp:
            h = harbor.HarborBackend(harbor="harbor", log=lambda *a: None).provision(self.plan(tv, tmp, None))
            self.assertEqual(Path(h.cmd[h.cmd.index("-p") + 1]), tv.path)
            self.assertNotIn("--extra-docker-compose", h.cmd)

    def test_mirror_keeps_links_and_never_writes_through(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            (src / "a" / "b").mkdir(parents=True)
            (src / "a" / "b" / "f.txt").write_text("frozen")
            (src / "instruction.md").write_text("frozen")
            (src / "link").symlink_to("a/b/f.txt")
            harbor._mirror(src, dst, {"instruction.md": "composed", "a/b/f.txt": "composed too"})
            self.assertEqual((src / "instruction.md").read_text(), "frozen")
            self.assertEqual((src / "a" / "b" / "f.txt").read_text(), "frozen")
            self.assertEqual((dst / "instruction.md").read_text(), "composed")
            self.assertTrue((dst / "link").is_symlink())
            self.assertEqual((dst / "link").read_text(), "composed too")


class CompCommandLine(unittest.TestCase):
    def test_apptainer_backend_options(self):
        from framework.competition import cli  # noqa: PLC0415
        a = SimpleNamespace(backend="apptainer", site="/x/site.toml", scheduler="slurm", env_file=None, keep=True,
                            video=False)
        self.assertEqual(cli.backend_options(a), {"site": "/x/site.toml", "scheduler": "slurm", "env_file": None,
                                                  "keep": True, "video": False})
        self.assertEqual(cli.backend_options(SimpleNamespace(backend="harbor", env_file="e")), {"env_file": "e"})
        with mock.patch("framework.backends.make") as make:
            from framework.competition.runner_port import FrameworkRunner  # noqa: PLC0415
            fr = FrameworkRunner("apptainer", runs_dir="/tmp/r", options={"competition": ARENA},
                                 backend_options=cli.backend_options(a))
            with mock.patch("framework.run.runner.Runner") as R:
                fr.run({"fixture_id": "F-1"})
            make.assert_called_once_with("apptainer", site="/x/site.toml", scheduler="slurm", env_file=None, keep=True,
                                         video=False)
            self.assertEqual(R.call_args.kwargs["options"], {"competition": ARENA})


if __name__ == "__main__":
    unittest.main(verbosity=1)
