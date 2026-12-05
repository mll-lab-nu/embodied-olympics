"""framework/task/image_names.py: the by-sport image names (tools/images/aliases.json) against the pins."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # run as a script from anywhere

from framework.task import image_names as N
from framework.task import images as P


class TableTest(unittest.TestCase):
    def setUp(self):
        self.al, self.pins = N.load(), P.load()

    def test_table_names_pinned_images(self):
        self.assertEqual(N.check_table(self.al, self.pins), [])
        self.assertEqual(self.al["repository"], "ghcr.io/mll-lab-nu/embodied-olympics")

    def test_every_released_task_has_names_for_all_its_images(self):
        for lock in sorted((N.REPO / "tasks").glob("*/manifest.lock.json")):
            tid = lock.parent.name
            self.assertIsNotNone(N.sport_of_task(tid, self.al), tid)
            tags = N.tags_for_task(tid, self.al, self.pins)
            want = {v["digest"] for v in P.lock_images(json.loads(lock.read_text())).values()}
            got = {self.pins["images"][self.al["tags"][t]["pin"]]["digest"] for t in tags}
            self.assertTrue(want <= got, tid)

    def test_every_sport_image_is_named(self):
        named = {self.al["tags"][t]["pin"] for t in self.al["tags"]}
        self.assertTrue(set(P.sport_images()) <= named)

    def test_sport_tags_match_their_tasks(self):
        for name, s in self.al["sports"].items():
            for p in s["task_prefixes"]:
                tids = [d.name for d in (N.REPO / "tasks").glob(p + "*")]
                for tid in tids:
                    self.assertTrue(set(N.tags_for_task(tid, self.al, self.pins)) <= set(s["tags"]), (name, tid))

    def test_targets(self):
        r = self.al["release"]
        self.assertEqual(N.tags_for("soccer-ssl", self.al),
                         [f"soccer-ssl-{r}", f"soccer-ssl-sumatra-{r}", f"train-base-{r}"])
        self.assertEqual(N.tags_for("athletics", self.al), [f"sprint-{r}", f"train-base-{r}", f"hurdles-{r}"])
        self.assertEqual(N.tags_for("train-base", self.al), [f"train-base-{r}"])
        self.assertEqual(N.tags_for(f"drone-{r}", self.al), [f"drone-{r}"])
        self.assertEqual(set(N.tags_for("all", self.al)), set(self.al["tags"]))
        with self.assertRaises(N.AliasError):
            N.tags_for("nope", self.al)
        with self.assertRaises(N.AliasError):
            N.tags_for_task("no-such-task", self.al, self.pins)

    def test_task_key_as_eo_run_takes_it(self):
        self.assertEqual(N.tags_for_task("soccer-ssl-duel-engineer", self.al, self.pins),
                         N.tags_for_task("soccer_ssl-duel-engineer-standard", self.al, self.pins))

    def test_plan_pulls_by_pinned_manifest(self):
        row, = N.plan(["hello-" + self.al["release"]], self.al, self.pins)
        pin = self.pins["images"][row["pin"]]
        self.assertEqual(row["digest"], pin["digest"])
        self.assertEqual(row["pull"], f"{self.al['repository']}@{pin['repo_digests'][0].split('@', 1)[1]}")


class PullTest(unittest.TestCase):
    ROW = {"tag": "x-1", "name": "reg/eo:x-1", "pin": "reg/old:0.1", "digest": "sha256:aa", "repo_digest": "sha256:bb",
           "pull": "reg/eo@sha256:bb"}

    def fake(self, ident):
        calls = []

        def run(cmd, timeout=0):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return calls, run, (lambda ref: {"Id": ident} if ident else None)

    def test_pull_checks_id_then_tags_both_names(self):
        calls, run, insp = self.fake("sha256:aa")
        self.assertEqual(N.pull([dict(self.ROW)], run=run, inspect=insp, log=lambda *a: None), [])
        self.assertEqual(calls, [["docker", "pull", "reg/eo@sha256:bb"],
                                 ["docker", "tag", "reg/eo@sha256:bb", "reg/eo:x-1"],
                                 ["docker", "tag", "reg/eo@sha256:bb", "reg/old:0.1"]])

    def test_pull_refuses_another_image(self):
        calls = []

        def run(cmd, timeout=0):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        bad = N.pull([dict(self.ROW)], run=run, inspect=lambda ref: {"Id": "sha256:cc"}, log=lambda *a: None)
        self.assertEqual(len(bad), 1)
        self.assertIn("not the pinned", bad[0])
        self.assertFalse([c for c in calls if c[1] == "tag"])        # nothing tagged
        self.assertEqual(calls[0][:2], ["docker", "pull"])

    def test_pull_failure_reported(self):
        def run(cmd, timeout=0):
            return subprocess.CompletedProcess(cmd, 1, "", "denied")
        bad = N.pull([dict(self.ROW)], run=run, inspect=lambda ref: None, log=lambda *a: None)
        self.assertEqual(len(bad), 1)
        self.assertIn("denied", bad[0])

    def test_dry_run_runs_nothing(self):
        out = []
        calls, run, insp = self.fake(None)
        self.assertEqual(N.pull([dict(self.ROW)], dry_run=True, run=run, inspect=insp, log=out.append), [])
        self.assertEqual(calls, [])
        self.assertEqual(out[0], "docker pull reg/eo@sha256:bb")

    def test_bad_table(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.json"
            p.write_text(json.dumps({"schema": "x"}))
            with self.assertRaises(N.AliasError):
                N.load(p)
        al = {"tags": {"t": {"pin": "missing:1"}}, "sports": {"s": {"tags": ["u"]}}}
        self.assertEqual(len(N.check_table(al, {"images": {}})), 2)


if __name__ == "__main__":
    unittest.main()
